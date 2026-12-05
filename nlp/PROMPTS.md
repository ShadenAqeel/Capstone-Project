# Prompts for Claude Code (Member 2)

One session per prompt, in order, `/clear` between them. Default model and effort unless a prompt says otherwise.

## 0. Port and set up

```
Read CLAUDE.md and nlp/SPEC.md, then nlp/ and Member 1's README.md.

Setup: create the branch member2 from the current branch. Create .venv, install requirements.txt plus pytest, ruff, pyyaml and the anthropic SDK, and write what you added to nlp/requirements.txt. Run the quick check from CLAUDE.md: 16 tests must pass.

Then step 0 of the spec, on branch m2/0-port. The archived repository is at ~/pmo-m2 (tag pfa-archive). Port into nlp/ only what still applies: the LLM client with its disk cache and structured output, the settings loader, and the number and date parsing. Extend the parsing to the English forms in the spec, with tests. Leave everything about PF-A behind: lexicon, D9, gate rules, record cards, retrieval.

Done means: quick check green, a list of what you ported and what you left, and one live call through the client that returns valid JSON (cost under 0.01 USD). Merge into member2. Then stop and show me your plan for step 1.
```

## 1. Development set and extraction

```
Steps 1 and 2 of nlp/SPEC.md, on branch m2/1-2-dev-extraction. Plan mode first.

Step 1: nlp/dev/build_dev.py writes the Arabic development reports, nlp/dev/dev_claims.csv and nlp/dev/dev_portfolio.csv from val-split projects only, as the spec describes. Show me three generated reports before going on.

Step 2: nlp/extract/regex_v1.py and nlp/extract/llm_v1.py (Claude Haiku), then point nlp.api.extract_claims at the LLM extractor.

Done means: both extractors scored on the development set from clean commits and logged; a test proves no held-out project is in the development set; the leakage-reviewer reports "clean" (one round). Then show both side by side per field with counts, and the claims where they disagree.
```

## 2. Verification baseline

```
Step 3 of nlp/SPEC.md, on branch m2/3-rules. Plan mode first.

Build nlp/verify/rules.py: evidence lookup, TF-IDF row selection, and the comparison rules, with the evidence tables as parameters. Tests for each rule: rounding, dates, the Arabic-to-English mapping, and missing evidence giving not_enough_evidence.

Done means: scored on the development set with the labeled claims and with extracted claims (--mode predicted), from clean commits, logged; reviewer "clean" (one round). Then show the scores by claim type and the errors grouped by cause.
```

## 3. NLI model

Use the stronger model for the plan of this one.

```
Step 4 of nlp/SPEC.md, on branch m2/4-nli. Plan mode first. In the plan, propose two multilingual NLI checkpoints with the source you checked for each (size, license, languages), and say how long fine-tuning should take on a Colab T4.

Build nlp/verify/pairs.py (training pairs from train projects, validation pairs from val projects, Arabic and English templates, the development-only wordings excluded), nlp/train_nli.ipynb (runs top to bottom in Colab from one uploaded pairs file, saves the model and a metrics file), and nlp/verify/nli.py (loads the model; zero-shot when no fine-tuned weights are present).

Score the zero-shot checkpoint on the development set now. I run the notebook in Colab myself; tell me exactly which file to upload and what to download back.

Done means: pairs built with a test that no held-out project and no development-only wording is in them; zero-shot scored and logged; the notebook checked for syntax; reviewer "clean" (one round).
```

## 4. Freeze, final test, write-up

```
Step 5 of nlp/SPEC.md. Do not change code under nlp/extract or nlp/verify in this session.

1. Score the fine-tuned NLI model on the development set (weights are in the path I give you) and log it.
2. nlp/RESULTS.md: the development comparison tables for extraction and verification, by claim type, with counts.
3. Set the frozen configuration in nlp/config/settings.yaml and commit. Stop there: I tag and run the final test myself, then give you the test result files.
```

After the test:

```
The final test results are in nlp/results/ (files starting with test_). Add them to nlp/RESULTS.md next to the development numbers, state how many test runs nlp/results/TEST_RUNS.md records, write nlp/ERROR_ANALYSIS.md (what each method got wrong and why, by cause), and draft report sections 7 and 9-A in nlp/REPORT_SECTIONS.md. Every number must match a result file.
```
