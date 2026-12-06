"""Run the delivered pipeline over a folder of reports: extract_claims, then verify, for every claim.

    python -m nlp.scripts.export_outputs nlp/dev_probe/reports --out nlp/outputs/dev_probe_outputs.json
    python -m nlp.scripts.export_outputs data/arabic_reports --out nlp/outputs/final_outputs.json   # final test only

The methods are the team functions of nlp.api (extraction llm-v1, verification hybrid, as settings.yaml declares).
Every file under the folder whose name does not start with a dot is one report (UTF-8 text), in path order. Writes one JSON object:
    {"repo": ..., "folder": ..., "reports": n, "counts_by_label": {...},
     "outputs": [{"report_file", "claim", "verdict"}, ...]}
Nothing is scored: there are no labels here. The final test folder (data/arabic_reports) is read only from a clean
tree on a tag m2-final-* (SPEC rule 2), and that run is appended to nlp/results/TEST_RUNS.md.
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from nlp import api, data
from nlp.evalkit.run import FINAL_TAG_PREFIX, RESULTS, repo_state
from nlp.schema import LABELS, check_claim, check_verdict


def is_test_folder(folder: Path) -> bool:
    """True for the final test folder, a folder inside it, or a folder that contains it (data/, the repository)."""
    test, folder = (data.data_dir() / "arabic_reports").resolve(), folder.resolve()
    return folder == test or test in folder.parents or folder in test.parents


def folder_is_not_exactly_the_test(folder: Path) -> bool:
    return folder.resolve() != (data.data_dir() / "arabic_reports").resolve()


def report_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and not any(part.startswith(".") for part in p.relative_to(folder).parts))


def export(folder: Path, extract=api.extract_claims, verify=api.verify) -> dict:
    outputs = []
    files = report_files(folder)
    for path in files:
        text = path.read_text(encoding="utf-8")
        for claim in extract(text):
            outputs.append({"report_file": path.relative_to(folder).as_posix(), "claim": check_claim(claim),
                            "verdict": check_verdict(verify(claim))})
    counts = Counter(o["verdict"]["label"] for o in outputs)
    return {"reports": len(files), "claims": len(outputs),
            "counts_by_label": {label: counts.get(label, 0) for label in LABELS},
            "counts_by_claim_type": dict(sorted(Counter(o["claim"]["type"] for o in outputs).items())),
            "outputs": outputs}


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    state = repo_state()
    test = is_test_folder(a.folder)
    if test and folder_is_not_exactly_the_test(a.folder):
        raise SystemExit("Give data/arabic_reports itself: a folder around it would read other files as reports.")
    if test and (state["dirty"] or not state["final_tag"]):
        raise SystemExit(f"The final test reports are read only from a clean tree on a tag {FINAL_TAG_PREFIX}*.")
    if test and a.out.exists():
        raise SystemExit(f"{a.out} exists: the final outputs are written once.")
    if not a.folder.is_dir():
        raise SystemExit(f"{a.folder} is not a folder")
    result = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "repo": state,
              "folder": a.folder.as_posix(), "extractor": "nlp.api:extract_claims", "verifier": "nlp.api:verify",
              **export(a.folder)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("reports", "claims", "counts_by_label", "counts_by_claim_type")},
                     ensure_ascii=False, indent=2))
    print(f"saved: {a.out}")
    if test:
        with open(RESULTS / "TEST_RUNS.md", "a", encoding="utf-8") as log:
            log.write(f"- {result['time_utc']} | export-outputs | llm-v1 + hybrid over {a.folder.as_posix()} | "
                      f"tag {state['final_tag']} | commit {state['commit']} | {a.out.as_posix()}\n")
    return result


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
