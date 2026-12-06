# Member 2: claim extraction and verification (`nlp/`)

Two functions for the team, in `nlp/api.py`:

| Function | Method (frozen in `nlp/config/settings.yaml`, `final:`) | Baseline |
|---|---|---|
| `extract_claims(text)` | llm-v1: Claude Haiku names each checkable sentence and its type; our code reads the value | regex-v2 |
| `verify(claim)` | hybrid: the fine-tuned NLI model chooses the record, rules compare the value | rules-tfidf |

The zero-shot and fine-tuned NLI verifiers are scored for comparison only. Results: `nlp/RESULTS.md`; errors:
`nlp/ERROR_ANALYSIS.md`; every scored run: `nlp/EXPERIMENTS.md`.

## Install

From the repository root, with Python 3.12 (the team's pinned packages have no wheels for newer versions):

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt -r nlp/requirements.txt
```

The data files go in `data/` as Member 1's README says (`reports.csv`, `facts.csv`, `demo_portfolio.csv`).

`extract_claims` calls the Claude API. Put the key in `.env` at the repository root as `ANTHROPIC_API_KEY=...`; the
SDK reads it at run time. Answers are cached under `nlp/cache/llm/`, so a text already processed costs nothing and
gives the same claims. Spend is capped by `llm.budget_usd` in `nlp/config/settings.yaml`.

## Where the weights go

`verify` needs the fine-tuned NLI weights (not in git: too large) in `nlp/models/nli-finetuned/`
(`verification.nli.finetuned_path`): `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json` and
`train_report.json`. Without them the first call stops with a message; there is no silent fallback. Two ways to get
them:

- Train on this machine (CPU is enough, slowly; the run is described in `nlp/results/step4_train_report.json`):

  ```bash
  caffeinate -i .venv/bin/python -m nlp.verify.train_local
  ```

- Or run `nlp/train_nli.ipynb` in Colab and copy the Drive folder `MyDrive/pmo-m2-nli/` to `nlp/models/nli-finetuned/`.

The weights are checked against the pinned base model revision and the training pairs (`nlp/verify/pairs.jsonl`)
before use. Where the team keeps a shared copy is still open (SPEC open question 4). The base checkpoint
(`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, MIT, pinned revision) is downloaded from the Hugging Face
Hub on first use.

## Calling the two functions

```python
from nlp.api import extract_claims, verify

text = open("report.txt", encoding="utf-8").read()
for claim in extract_claims(text):
    verdict = verify(claim)
    print(claim["type"], claim["value"], verdict["label"], verdict["reason"])
```

A claim is `{claim, project, type, value, date}`: the sentence as written, the World Bank project ID the text names
(or `None`), one of the claim types of `nlp/schema.py`, the value in its record form (a number, an ISO date or text;
`None` when the text does not state one) and `date` (`None` for now). A verdict is `{label, evidence, reason}`:
`consistent`, `contradicting` or `not_enough_evidence`; the record used as `{file, ref, value}` or `None`; one
sentence for a PMO reader. When no record is found the label is `not_enough_evidence`, never `contradicting`; but a
record the model finds relevant may be the wrong one, and then a claim can come out `contradicting` (nlp/RESULTS.md,
the known risk of part 1c, and nlp/ERROR_ANALYSIS.md).

The evidence is read from `data/` (`reports.csv`, `facts.csv`, `demo_portfolio.csv`) and the development task table.
Two assumptions are open with the team and written in `settings.yaml` (`final.assumptions`): a project's latest
report is the evidence, and a number is consistent at the precision it is written at.

To run both over a folder of reports and save one JSON file with counts by label:

```bash
.venv/bin/python -m nlp.scripts.export_outputs nlp/dev_probe/reports --out nlp/outputs/dev_probe_outputs.json
```

## Checks and scoring

```bash
.venv/bin/python -m pytest nlp/tests -m "not slow"
```

```bash
.venv/bin/ruff check nlp
```

```bash
.venv/bin/python -m nlp.evalkit.run --set dev_hard --task verification --verifier nlp.verify.hybrid:verify --label my-run
```

The final test runs once per method from tag `m2-final-1`, by the user: `bash nlp/scripts/final_test.sh`. Every test
run is counted in `nlp/results/TEST_RUNS.md`.
