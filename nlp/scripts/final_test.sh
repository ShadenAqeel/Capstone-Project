#!/usr/bin/env bash
# The final test of Member 2's methods, once per method (SPEC section 3, rule 3). For the user to run in Terminal,
# from the repository root, on a clean checkout of tag m2-final-1:
#
#     git checkout m2-final-1 && bash nlp/scripts/final_test.sh
#
# Runs, each once:
#   extraction            regex-v2 (baseline), llm-v1
#   verification, labeled rules-tfidf (baseline), nli-zero-shot, nli-finetuned, hybrid
#   end to end            llm-v1 + hybrid (the delivered system), regex-v2 + rules-tfidf (the baselines)
#   then nlp.scripts.export_outputs on data/arabic_reports -> nlp/outputs/final_outputs.json
# A method whose label is already in nlp/results/TEST_RUNS.md is refused, never run again. Each run is written there
# as "started" before it begins, so a run that crashes after reading the test is still counted and is not repeated;
# evalkit adds its own line when the run is saved. evalkit itself refuses a dirty tree or a commit without a tag
# m2-final-*.
# The export runs last: it writes nlp/outputs/, which would make the tree dirty for any run after it.
set -euo pipefail

TAG=m2-final-1
cd "$(git rev-parse --show-toplevel)"
PY=${PYTHON:-.venv/bin/python}
RUNS=nlp/results/TEST_RUNS.md
OUT=nlp/outputs/final_outputs.json

if ! git tag --points-at HEAD | grep -qx "$TAG"; then
  echo "HEAD is not tag $TAG: git checkout $TAG first." >&2; exit 1
fi
if [ -n "$(git status --porcelain -- . ':(exclude)nlp/results')" ]; then
  echo "The tree is not clean (nlp/results aside): commit or stash first." >&2; exit 1
fi

already() { [ -f "$RUNS" ] && grep -q "| $1 |" "$RUNS"; }
started() { echo "- $(date -u +%Y-%m-%dT%H:%M:%S+00:00) | $1 | started by final_test.sh | tag $TAG | commit $(git rev-parse --short HEAD)" >> "$RUNS"; }

run() {   # label, then evalkit arguments
  local label=$1; shift
  if already "$label"; then
    echo "refused: $label is already in $RUNS (one test run per method)"; return 0
  fi
  echo "== $label"
  started "$label"
  "$PY" -m nlp.evalkit.run --set test --label "$label" "$@"
}

run final-regex-v2       --task extraction --extractor nlp.extract.regex_v1:extract
run final-llm-v1         --task extraction --extractor nlp.extract.llm_v1:extract

run final-rules-tfidf    --task verification --verifier nlp.verify.rules:verify
run final-nli-zero-shot  --task verification --verifier nlp.verify.nli:verify_zero_shot
run final-nli-finetuned  --task verification --verifier nlp.verify.nli:verify_finetuned
run final-hybrid         --task verification --verifier nlp.verify.hybrid:verify

run final-system-llm-hybrid        --task verification --mode predicted \
    --extractor nlp.extract.llm_v1:extract --verifier nlp.verify.hybrid:verify
run final-system-regex-rules-tfidf --task verification --mode predicted \
    --extractor nlp.extract.regex_v1:extract --verifier nlp.verify.rules:verify

if already export-outputs || [ -e "$OUT" ]; then
  echo "refused: the final outputs were already exported ($OUT or $RUNS)"
else
  echo "== export-outputs"
  started export-outputs
  "$PY" -m nlp.scripts.export_outputs data/arabic_reports --out "$OUT"
fi
echo "Done. Runs so far:"; cat "$RUNS"
