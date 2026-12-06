# Member 2: claim extraction (②) and verification (③)

Source: the team's project plan of 2026-12-05 ("Status Report Verification and Portfolio Risk System") and Member 1's README. A proof of concept with two days of work. Data facts below were checked against the files on 2026-12-05.

## 1. What Member 2 delivers

| Function | Returns | Proposed method | Baseline |
|---|---|---|---|
| `extract_claims(text)` | `[{claim, project, type, value, date}]` | LLM (Claude Haiku) with a fixed JSON format | Regex |
| `verify(claim)` | `{label, evidence, reason}` | Multilingual NLI transformer, fine-tuned on claim–evidence pairs | Rules + TF-IDF |

Also: the comparison tables against both baselines, the error analysis, and report sections 7 (Methodology) and 9-A (extraction and verification).

The objects are plain dicts, checked by `nlp/schema.py`. Labels are `consistent`, `contradicting`, `not_enough_evidence`. Claim types are the eleven used in Member 1's test file: `disbursed`, `pct`, `closing`, `closing_original`, `rating`, `action_status`, `action_owner`, `indicator`, `task_finish`, `task_status`, `none`. Values are a plain number, an ISO date or text, as the type requires; a `none` claim has no value.

## 2. The data

| File | What it is for Member 2 |
|---|---|
| `data/reports.csv` | 1,337 reports of 192 projects. `key_issues` (present in 925) is real English report text. Ratings, closing dates, financing, disbursed amount and percentage per report |
| `data/facts.csv` | 95,870 facts: indicator 63,379, disbursement 10,356, action_plan 9,132, key_date 6,621, rating 6,382 |
| `data/demo_portfolio.csv` | 32 tasks of the four demo projects, with planned finish and status |
| `data/test_claims.csv`, `data/arabic_reports/` | **Final test only.** 10 Arabic reports, 5 claims each: 20 consistent, 20 contradicting, 10 not enough evidence |

Known about the test without reading its claims (from the README and from category counts only):
- Every labeled sentence is an exact substring of its report.
- Evidence sits in `reports.csv` for 24 claims, `facts.csv` for 9, `demo_portfolio.csv` for 7, and nowhere for 10.
- The 10 claims of type `none` are the 10 with no evidence file.
- The test projects are exactly the four projects of `demo_portfolio.csv`. Member 1's `split` column puts three of them in `train` and one in `val`.

## 3. Rules

1. **Held-out projects.** Nothing about a project of `demo_portfolio.csv` is used to build training or development examples. Use `nlp.data.projects_in("train")` and `projects_in("val")`, never the `split` column directly.
2. **The test stays unread.** Nobody working on Member 2's code reads `data/test_claims.csv`, `data/arabic_reports/` or `generate_demo.py` (it builds the test). Code may read them only inside `nlp.evalkit.run --set test`, and (added at the freeze, in the user's plan) `nlp.scripts.export_outputs` on `data/arabic_reports` itself, which refuses to run off a clean tree on a tag `m2-final-*`.
3. **One test run per method**, from a clean tree on a tag `m2-final-*`. Every run is counted in `nlp/results/TEST_RUNS.md`, and the report states the count. No change to code, prompts or settings after the first test run without saying so in the report.
4. **Numbers come from files in `nlp/results/`.** No remembered or estimated numbers anywhere.
5. **Report what the comparison shows.** If the rules baseline beats the NLI model on numeric claims, that is the result. Do not tune until the proposed method wins.

## 4. Steps

Each step ends with the quick check green, a scored development run saved, and a line in `nlp/EXPERIMENTS.md`.

### Step 0: port (about 1 hour)
Bring over from the archived repository (`~/pmo-m2`, tag `pfa-archive`) what still applies: the LLM client with its disk cache and structured output, the Arabic number and date parsing, and the settings loader. Extend the parsing to English forms ("US$ 56.59 million", "45 percent", "30-Jun-2029"). Leave the rest behind.

### Step 1: a development set of our own (about 1.5 hours)
`nlp/dev/build_dev.py` writes short Arabic status reports and `nlp/dev/dev_claims.csv` in the columns of the test file, from **val-split projects** only.
- Same shape as the test: 5 claims per report, the three labels in a 2:2:1 mix, all eleven claim types.
- Our own sentence templates, at least three wordings per claim type. The test's wording is unknown, so one wording per type is kept for development only and never used in training pairs.
- Task claims need a task table, and only held-out projects have one. Build a small invented one for the development projects (`nlp/dev/dev_portfolio.csv`, same columns). Evidence tables are therefore parameters of `verify`, not fixed paths.
- A consistent claim copies a record; a contradicting one changes it (amount, percentage, date, rating, status, owner, target); a `none` claim states something no record holds.

### Step 2: extraction (about 3 hours)
- `nlp/extract/regex_v1.py`: amounts, percentages, dates, ratings and statuses, in Arabic and English. The baseline.
- `nlp/extract/llm_v1.py`: Claude Haiku with a JSON schema. The model returns the sentence exactly as written and what it states; values are parsed by our code, not produced by the model. Few-shot examples come from development reports other than the one being processed.
- `project`: read from the text when it names a project; otherwise `None`. Never guessed.
- Also run both on `key_issues` of a few development reports and keep the output as a qualitative example for the report (there are no labels for English text).

Scored by `python -m nlp.evalkit.run --set dev --task extraction --extractor <module:function> --label <name>`.

### Step 3: verification baseline, rules + TF-IDF (about 2 hours)
- Find the evidence: the claim's project and type select the table and field; TF-IDF picks the row when several qualify (indicators, action items, tasks).
- Compare: a number is consistent when it equals the record rounded to the precision written in the claim (45 against 45.27 is consistent, 60 is not). Dates must be equal. Ratings, statuses and owners are compared after mapping Arabic wording to the record's English value, from a table in `nlp/config/`.
- No record of that kind for that project, or a `none` claim: `not_enough_evidence`. Missing evidence is never `contradicting`.
- `evidence` in the verdict names the file, the row and the value used.

### Step 4: NLI model (about 3 to 4 hours)
- Pairs from `facts.csv` and `reports.csv` of **train** projects: the claim sentence (Arabic and English templates) against the evidence row written as a sentence. Three labels as in step 1. Validation pairs from val projects.
- Start from a multilingual NLI checkpoint (look up current candidates and their licenses; do not pick from memory). Fine-tune in Colab with a GPU: `nlp/train_nli.ipynb`, runnable top to bottom, pairs uploaded as one file.
- If there is no time to fine-tune, use the checkpoint as it is and report it as zero-shot (the plan allows this).
- The weights are too large for git. Put them where the app can load them and record how (open question 4).
- Score it alone and report **by claim type**: NLI models are weak at arithmetic, so the numeric types are where the baseline may win.

### Step 5: freeze, test once, write up (about 3 hours)
- Declare the configuration in `nlp/config/settings.yaml`, commit, tag `m2-final-1`.
- Run the test once per method: both extractors, both verifiers on the labeled claims, and the full pipeline (`--mode predicted`).
- `nlp/RESULTS.md`: the two comparison tables with counts. `nlp/ERROR_ANALYSIS.md`: what each method got wrong and why, by cause.
- Report sections 7 and 9-A, with every number traced to a result file.

## 5. If time runs out
Cut in this order: fine-tuning (use zero-shot NLI), English extraction examples, the LLM few-shot rotation (fixed examples). Never cut: both baselines, the development set, the single test run.

## 6. Open questions for the team
1. Which report of a project is the evidence for a claim: its latest one?
2. Does a rounded number count as consistent (45% against 45.27%)?
3. Do the Arabic reports name their project in the text, so `project` can be extracted, or is it given at upload?
4. Where do the NLI weights live so the app can load them (Hugging Face Hub, a shared drive)?
5. Push access to the shared repository, and confirmation that Member 2's code lives in `nlp/`.
6. `checked_by` in the test file must be filled by someone other than Member 2.
